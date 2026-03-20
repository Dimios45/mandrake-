"""
Audit: Is our CLS=0.632 real or overfitted to the LOFO evaluation?

Checks:
1. How much variance across random seeds? (if CLS varies wildly, it's noise)
2. Does the 9-feature set make biological sense?
3. Nested CV: hold out one family entirely from ALL decisions (feature selection + model training)
4. Permutation test: shuffle labels and see if we can still get high CLS
5. Compare Lasso feature selection stability across folds
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_recall_curve, auc, f1_score
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Lasso
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings("ignore")

sequences = pd.read_csv("data/rt_sequences.csv")
features = pd.read_csv("data/handcrafted_features.csv")
df = sequences.merge(features, on="rt_name", how="left")
y_active = df["active"].values
y_efficiency = df["pe_efficiency_pct"].values
families = df["rt_family_x"].values
rt_names = df["rt_name"].values
unique_families = sorted(set(families))

for col in features.columns:
    if features[col].dtype == object and col not in ["rt_name", "rt_family", "yxdd_seq"]:
        features[col] = pd.to_numeric(
            features[col].map({"TRUE": 1, "FALSE": 0}).fillna(features[col]), errors="coerce")

skip = {"rt_name", "rt_family", "yxdd_seq"}
hc_cols = [c for c in features.columns if c not in skip]
X_all = features[hc_cols].copy()
for col in hc_cols:
    X_all[col] = pd.to_numeric(X_all[col], errors="coerce")
X_full = X_all.values.astype(float)

FEAT_9 = ['t55_raw', 'D2_D3_dist', 'triad_best_rmsd', 'hairpin_pass',
          'foldseek_TM_Telomerase', 'sasa_per_res', 'rama_fav', 'fingers_mean_pot', 'connection_mean_pot']
X_9 = X_all[FEAT_9].values.astype(float)

def pr_auc(yt, ys):
    prec, rec, _ = precision_recall_curve(yt, ys)
    return auc(rec, prec)

def weighted_spearman(ye, ys):
    w = ye + 0.1
    rt, rp = pd.Series(ye).rank().values, pd.Series(ys).rank().values
    ws = w.sum()
    mrt, mrp = np.sum(w*rt)/ws, np.sum(w*rp)/ws
    cov = np.sum(w*(rt-mrt)*(rp-mrp))/ws
    srt, srp = np.sqrt(np.sum(w*(rt-mrt)**2)/ws), np.sqrt(np.sum(w*(rp-mrp)**2)/ws)
    return max(0.0, cov/(srt*srp)) if srt > 1e-10 and srp > 1e-10 else 0.0

def cls_score(ya, ye, ys):
    p, w = pr_auc(ya, ys), weighted_spearman(ye, ys)
    return (2*p*w/(p+w) if p+w > 1e-10 else 0), p, w

def lofo(mfn, X, yt, scale=False):
    preds = np.zeros(len(yt))
    for fam in unique_families:
        te, tr = families == fam, families != fam
        imp = SimpleImputer(strategy="median")
        Xtr, Xte = imp.fit_transform(X[tr]), imp.transform(X[te])
        if scale:
            sc = StandardScaler()
            Xtr, Xte = sc.fit_transform(Xtr), sc.transform(Xte)
        m = mfn()
        m.fit(Xtr, yt[tr])
        preds[te] = m.predict(Xte)
    return preds

# ─────────────────────────────────────────────
# TEST 1: Seed variance — how stable is CLS?
# ─────────────────────────────────────────────
print("="*70)
print("TEST 1: Random seed stability (9 features, best GB config)")
print("="*70)

seed_cls = []
for s in range(50):
    preds = lofo(
        lambda s=s: GradientBoostingRegressor(
            n_estimators=800, learning_rate=0.08, max_depth=2,
            min_samples_leaf=4, subsample=1.0, random_state=s),
        X_9, y_efficiency)
    c, p, w = cls_score(y_active, y_efficiency, preds)
    seed_cls.append(c)

seed_cls = np.array(seed_cls)
print(f"  CLS across 50 seeds:")
print(f"    Mean:   {seed_cls.mean():.4f}")
print(f"    Std:    {seed_cls.std():.4f}")
print(f"    Min:    {seed_cls.min():.4f}")
print(f"    Max:    {seed_cls.max():.4f}")
print(f"    Median: {np.median(seed_cls):.4f}")
print(f"    >0.5:   {(seed_cls > 0.5).sum()}/50")
print(f"    >0.4:   {(seed_cls > 0.4).sum()}/50")
print(f"    >0.3:   {(seed_cls > 0.3).sum()}/50")

# ─────────────────────────────────────────────
# TEST 2: Permutation test — shuffle labels
# ─────────────────────────────────────────────
print(f"\n{'='*70}")
print("TEST 2: Permutation test (shuffled labels)")
print("="*70)

rng = np.random.RandomState(42)
perm_cls = []
for i in range(200):
    # Shuffle active labels AND efficiency together (maintain pairing)
    idx = rng.permutation(len(y_active))
    y_act_perm = y_active[idx]
    y_eff_perm = y_efficiency[idx]

    preds = lofo(
        lambda: GradientBoostingRegressor(
            n_estimators=800, learning_rate=0.08, max_depth=2,
            min_samples_leaf=4, subsample=1.0, random_state=42),
        X_9, y_eff_perm)
    c, p, w = cls_score(y_act_perm, y_eff_perm, preds)
    perm_cls.append(c)

perm_cls = np.array(perm_cls)
real_cls = seed_cls.mean()
p_value = (perm_cls >= real_cls).sum() / len(perm_cls)
print(f"  Real CLS (mean over seeds): {real_cls:.4f}")
print(f"  Permutation CLS: mean={perm_cls.mean():.4f}, max={perm_cls.max():.4f}")
print(f"  p-value: {p_value:.4f} ({(perm_cls >= real_cls).sum()}/{len(perm_cls)} permutations >= real)")
print(f"  Conclusion: {'SIGNIFICANT (not random)' if p_value < 0.05 else 'NOT SIGNIFICANT (could be random!)'}")

# ─────────────────────────────────────────────
# TEST 3: Nested CV — feature selection INSIDE each fold
# ─────────────────────────────────────────────
print(f"\n{'='*70}")
print("TEST 3: Nested CV (Lasso selection INSIDE each LOFO fold)")
print("="*70)

nested_preds = np.zeros(len(y_active))
for fam in unique_families:
    te = families == fam
    tr = ~te

    # Step 1: Lasso feature selection on TRAINING data only
    imp = SimpleImputer(strategy="median")
    Xtr_imp = imp.fit_transform(X_full[tr])
    Xte_imp = imp.transform(X_full[te])

    sc = StandardScaler()
    Xtr_sc = sc.fit_transform(Xtr_imp)
    Xte_sc = sc.transform(Xte_imp)

    lasso = Lasso(alpha=1.0, max_iter=10000)
    lasso.fit(Xtr_sc, y_efficiency[tr])
    selected = np.abs(lasso.coef_) > 1e-6
    n_sel = selected.sum()
    sel_names = [hc_cols[i] for i in range(len(hc_cols)) if selected[i]]

    if n_sel == 0:
        # Fallback: use top 9 by absolute coefficient
        top_idx = np.argsort(-np.abs(lasso.coef_))[:9]
        selected = np.zeros(len(hc_cols), dtype=bool)
        selected[top_idx] = True
        n_sel = 9
        sel_names = [hc_cols[i] for i in top_idx]

    # Step 2: Train GB on selected features
    Xtr_sel = Xtr_imp[:, selected]
    Xte_sel = Xte_imp[:, selected]

    gb = GradientBoostingRegressor(
        n_estimators=800, learning_rate=0.08, max_depth=2,
        min_samples_leaf=4, subsample=1.0, random_state=42)
    gb.fit(Xtr_sel, y_efficiency[tr])
    nested_preds[te] = gb.predict(Xte_sel)

    n_act = y_active[te].sum()
    print(f"  {fam:25s} | {n_sel:2d} features selected | test: n={te.sum()}, active={n_act}")
    print(f"    Features: {sel_names[:10]}{'...' if len(sel_names) > 10 else ''}")

c, p, w = cls_score(y_active, y_efficiency, nested_preds)
print(f"\n  Nested CV CLS: {c:.4f} | PR-AUC={p:.4f} | WSpearman={w:.4f}")
print(f"  (vs non-nested best: 0.616)")
print(f"  Conclusion: {'Robust! Nested CV still strong' if c > 0.35 else 'OVERFITTED — nested CV much worse'}")

# ─────────────────────────────────────────────
# TEST 4: Feature selection stability
# ─────────────────────────────────────────────
print(f"\n{'='*70}")
print("TEST 4: Lasso feature stability across LOFO folds")
print("="*70)

from collections import Counter
all_selected = []
for fam in unique_families:
    tr = families != fam
    imp = SimpleImputer(strategy="median")
    Xtr = imp.fit_transform(X_full[tr])
    sc = StandardScaler()
    Xtr = sc.fit_transform(Xtr)

    for alpha in [0.5, 1.0]:
        lasso = Lasso(alpha=alpha, max_iter=10000)
        lasso.fit(Xtr, y_efficiency[tr])
        sel = [hc_cols[i] for i in range(len(hc_cols)) if abs(lasso.coef_[i]) > 1e-6]
        all_selected.extend(sel)

counts = Counter(all_selected)
print(f"  Features selected in multiple folds (out of 14 fold×alpha combos):")
for feat, count in counts.most_common(20):
    in_9 = "★" if feat in FEAT_9 else " "
    print(f"    {feat:30s}: {count:2d}/14 {in_9}")

# ─────────────────────────────────────────────
# TEST 5: Per-family fold analysis
# ─────────────────────────────────────────────
print(f"\n{'='*70}")
print("TEST 5: Per-family fold performance (best model)")
print("="*70)

preds_best = lofo(
    lambda: GradientBoostingRegressor(
        n_estimators=800, learning_rate=0.08, max_depth=2,
        min_samples_leaf=4, subsample=1.0, random_state=42),
    X_9, y_efficiency)

for fam in unique_families:
    mask = families == fam
    n = mask.sum()
    n_act = y_active[mask].sum()
    fam_preds = preds_best[mask]
    fam_act = y_active[mask]
    fam_eff = y_efficiency[mask]

    # Simple accuracy at threshold
    thresh = np.median(preds_best)
    binary = (fam_preds >= thresh).astype(int)
    acc = (binary == fam_act).mean()

    # Ranking within fold
    if n_act > 0 and n_act < n:
        # Can compute PR-AUC for this fold
        fold_pr = pr_auc(fam_act, fam_preds)
        print(f"  {fam:25s} | n={n:2d} active={n_act} | fold_PR-AUC={fold_pr:.4f} | acc={acc:.1%}")
    else:
        print(f"  {fam:25s} | n={n:2d} active={n_act} | (single-class fold) | acc={acc:.1%}")

    # Show individual predictions
    for j in np.where(mask)[0]:
        status = "ACTIVE" if y_active[j] else "inactive"
        print(f"    {rt_names[j]:25s} {status:8s} eff={y_efficiency[j]:5.1f}% pred={preds_best[j]:6.2f}")

print(f"\n{'='*70}")
print("OVERALL AUDIT SUMMARY")
print("="*70)
print(f"  Seed stability:     mean={seed_cls.mean():.4f} ± {seed_cls.std():.4f}")
print(f"  Permutation p-val:  {p_value:.4f}")
print(f"  Nested CV CLS:      {c:.4f}")
print(f"  Non-nested CLS:     0.616 (single seed)")
print(f"  Feature stability:  {sum(1 for _,c in counts.most_common() if c >= 10)}/top features in ≥10/14 folds")
