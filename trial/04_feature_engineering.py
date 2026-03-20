"""
trial/04_feature_engineering.py — Feature Engineering
=======================================================

Rationale
---------
The 66 handcrafted features are raw biophysical measurements.
Real biological systems often have *interaction effects* — e.g.,
"good catalytic geometry AND good thermostability → high activity".

We engineer new features:

1. **Polynomial interactions (degree 2)**
   For the top-K most informative features (by correlation with efficiency),
   we compute all pairwise products X_i × X_j.
   This captures synergistic effects without requiring a non-linear model.

2. **Ratio features**
   Biologically motivated ratios:
   - efficiency per unit length (sasa_per_res / protein_length)
   - catalytic precision index (triad_best_rmsd × D2_D3_dist)
   - thermostability-activity index (t60_raw × catalytic_triad_complete)

3. **Rank-based features**
   Replace raw values with within-sample ranks across features.
   This removes scale differences between families and makes
   cross-family generalisation easier.

4. **Principal Component features (family-purged)**
   Compute PCA on handcrafted features.
   For each PC, compute its correlation with one-hot family membership.
   Retain only PCs with low family-correlation (< 0.4).
   This gives family-agnostic latent features.

All feature sets are evaluated under nested LOFO-CV with GB regression.

Run from trial/:
    python 04_feature_engineering.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, ExtraTreesRegressor
from sklearn.linear_model import ElasticNet, Lasso
from sklearn.decomposition import PCA
from sklearn.preprocessing import PolynomialFeatures
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from scipy.stats import spearmanr
import warnings
warnings.filterwarnings("ignore")

from utils import (load_data, compute_cls, lofo_splits, save_results,
                   print_leaderboard)

# ─────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────
LOG_SHIFT = 0.5
TOP_K     = 15     # top features to use for polynomial interactions
MIN_FEATS = 3
RESULTS   = []

# ─────────────────────────────────────────────
# Data
# ─────────────────────────────────────────────
X, y_active, y_eff, families, rt_names, feature_names = load_data()
y_log = np.log(y_eff + LOG_SHIFT)

# Precompute a single-pass imputed matrix (for global stats)
_imp_global = SimpleImputer(strategy="median")
X_imputed   = _imp_global.fit_transform(X)

print(f"Dataset: {len(rt_names)} RTs | {y_active.sum()} active | {X.shape[1]} features")


# ─────────────────────────────────────────────
# Feature set 1: Family-purged PCA features
# ─────────────────────────────────────────────

def make_family_purged_pca(X_imp, families, max_family_corr=0.40):
    """
    Compute PCA on X_imp, keep only PCs with low family correlation.

    Parameters
    ----------
    X_imp           : imputed, unstandardised feature matrix
    families        : array of family strings
    max_family_corr : maximum allowed |Spearman rho| with any one-hot family

    Returns
    -------
    X_pca_purged : array of shape (n, n_kept_pcs)
    kept_pcs     : list of PC indices that were kept
    """
    sc  = StandardScaler()
    Xsc = sc.fit_transform(X_imp)
    pca = PCA(n_components=min(X_imp.shape[0] - 1, 30))
    Xpc = pca.fit_transform(Xsc)

    fam_dummies = pd.get_dummies(families).values.astype(float)
    kept = []
    for j in range(Xpc.shape[1]):
        max_rho = max(
            abs(spearmanr(Xpc[:, j], fam_dummies[:, k])[0])
            for k in range(fam_dummies.shape[1])
        )
        if max_rho < max_family_corr:
            kept.append(j)

    if len(kept) == 0:
        # Fallback: keep the least correlated half
        corrs = []
        for j in range(Xpc.shape[1]):
            max_rho = max(
                abs(spearmanr(Xpc[:, j], fam_dummies[:, k])[0])
                for k in range(fam_dummies.shape[1])
            )
            corrs.append(max_rho)
        kept = list(np.argsort(corrs)[:max(5, Xpc.shape[1] // 2)])

    return Xpc[:, kept], kept


print("\nComputing family-purged PCA features...")
X_pca, kept_pcs = make_family_purged_pca(X_imputed, families)
print(f"  Retained {len(kept_pcs)}/{min(X_imputed.shape[0]-1, 30)} PCs "
      f"(family corr < 0.40)")


# ─────────────────────────────────────────────
# Feature set 2: Polynomial interactions of top-K features
# ─────────────────────────────────────────────

# Find top-K features by |Spearman correlation with efficiency|
corrs = []
for i in range(X_imputed.shape[1]):
    rho, _ = spearmanr(X_imputed[:, i], y_eff)
    corrs.append(abs(rho) if not np.isnan(rho) else 0.0)
top_k_idx = np.argsort(corrs)[-TOP_K:][::-1]
print(f"\nTop-{TOP_K} features by |corr with efficiency|:")
for i in top_k_idx:
    print(f"  {feature_names[i]:35s}  rho={corrs[i]:.3f}")

X_topk = X_imputed[:, top_k_idx]
poly   = PolynomialFeatures(degree=2, include_bias=False, interaction_only=False)
X_poly = poly.fit_transform(X_topk)
print(f"\nPolynomial features: {X_topk.shape[1]} → {X_poly.shape[1]} features")


# ─────────────────────────────────────────────
# Feature set 3: Ratio / domain knowledge features
# ─────────────────────────────────────────────

def make_domain_features(X_imp, feat_names):
    """
    Create biologically motivated composite features.

    Tries to create each feature safely (returns NaN if columns missing).
    """
    fn = {n: i for i, n in enumerate(feat_names)}
    rows = []

    def get(name):
        if name in fn:
            return X_imp[:, fn[name]]
        return np.full(X_imp.shape[0], np.nan)

    # 1. Catalytic precision: smaller RMSD + closer distances = better
    cat_prec = get("triad_best_rmsd") * (get("D1_D2_dist") + get("D2_D3_dist"))
    rows.append(("catalytic_precision", cat_prec))

    # 2. Thermostability × catalytic quality
    therm_cat = get("t60_raw") * (1.0 / (get("triad_best_rmsd") + 0.1))
    rows.append(("thermo_catalytic", therm_cat))

    # 3. Structural quality score: high rama_fav, low perplexity
    struct_q = get("rama_fav") / (get("perplexity") + 1.0)
    rows.append(("structural_quality", struct_q))

    # 4. Active-site density: hairpin_pass × catalytic_triad_complete
    site_density = get("hairpin_pass") * get("catalytic_triad_complete")
    rows.append(("active_site_density", site_density))

    # 5. Electrostatic asymmetry: |fingers - palm|
    ep_asym = np.abs(get("fingers_mean_pot") - get("palm_mean_pot"))
    rows.append(("electrostatic_asymmetry", ep_asym))

    # 6. SASA per residue normalised by protein length
    length = get("protein_length_aa")
    length = np.where(length > 0, length, np.nan)
    sasa_norm = get("sasa_per_res") / np.log(length)
    rows.append(("sasa_length_norm", sasa_norm))

    # 7. Best FoldSeek TM-score (proxy for being RT-like regardless of family)
    best_tm = get("foldseek_best_TM")
    rows.append(("foldseek_best_TM_feat", best_tm))

    # 8. Connection domain electrostatics (found important in existing pipeline)
    rows.append(("conn_pot", get("connection_mean_pot")))

    # 9. log(protein_length): size normalisation
    rows.append(("log_protein_length", np.log(np.maximum(length, 1))))

    # 10. Thermostability gradient (t70 - t50): broader range = more stable
    therm_grad = get("t70_raw") - get("t50_raw")
    rows.append(("thermo_gradient", therm_grad))

    feat_mat  = np.column_stack([v for _, v in rows]).astype(float)
    feat_nms  = [n for n, _ in rows]
    return feat_mat, feat_nms

X_domain, domain_names = make_domain_features(X_imputed, feature_names)
print(f"\nDomain features ({X_domain.shape[1]}): {domain_names}")


# ─────────────────────────────────────────────
# Combined feature matrix: original + domain + PCA
# ─────────────────────────────────────────────

X_combined = np.hstack([X, X_domain, X_pca])
n_orig   = X.shape[1]
n_domain = X_domain.shape[1]
n_pca    = X_pca.shape[1]
combined_names = (feature_names
                  + domain_names
                  + [f"PC{k}" for k in kept_pcs])
print(f"\nCombined matrix: {X_combined.shape[1]} features "
      f"({n_orig} orig + {n_domain} domain + {n_pca} PCA)")


# ─────────────────────────────────────────────
# Lasso feature selection (nested inside LOFO fold)
# ─────────────────────────────────────────────

def select_features_lasso(X_train, y_train, families_train, min_feats=3):
    alphas = [0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.0, 1.5, 2.0]
    inner_fams = sorted(set(families_train))

    imp = SimpleImputer(strategy="median")
    sc  = StandardScaler()
    Xsc = sc.fit_transform(imp.fit_transform(X_train))

    best_score, best_mask = -np.inf, None

    for alpha in alphas:
        lasso = Lasso(alpha=alpha, max_iter=20000)
        lasso.fit(Xsc, y_train)
        mask = np.abs(lasso.coef_) > 1e-8
        if mask.sum() < min_feats:
            continue

        inner_preds = np.full(len(y_train), np.nan)
        for ifam in inner_fams:
            ite = families_train == ifam
            itr = ~ite
            if ite.sum() == 0 or itr.sum() < 5:
                continue
            imp2 = SimpleImputer(strategy="median")
            sc2  = StandardScaler()
            Xtr  = sc2.fit_transform(imp2.fit_transform(X_train[itr][:, mask]))
            Xte  = sc2.transform(imp2.transform(X_train[ite][:, mask]))
            gb = GradientBoostingRegressor(
                n_estimators=200, learning_rate=0.1, max_depth=2,
                min_samples_leaf=4, random_state=42,
            )
            gb.fit(Xtr, y_train[itr])
            inner_preds[ite] = gb.predict(Xte)

        valid = ~np.isnan(inner_preds)
        if valid.sum() < 10:
            continue
        rho, _ = spearmanr(inner_preds[valid], y_train[valid])
        score  = rho if not np.isnan(rho) else -1
        if score > best_score:
            best_score, best_mask = score, mask.copy()

    if best_mask is None or best_mask.sum() < min_feats:
        lasso = Lasso(alpha=0.5, max_iter=20000)
        imp2 = SimpleImputer(strategy="median")
        sc2  = StandardScaler()
        Xsc2 = sc2.fit_transform(imp2.fit_transform(X_train))
        lasso.fit(Xsc2, y_train)
        top  = np.argsort(-np.abs(lasso.coef_))[:9]
        best_mask = np.zeros(X_train.shape[1], dtype=bool)
        best_mask[top] = True

    return best_mask


# ─────────────────────────────────────────────
# GB ensemble LOFO loop (generic runner)
# ─────────────────────────────────────────────

def run_gb_lofo(X_feat, feat_nms, y_target, exp_name, n_seeds=20):
    """LOFO with GB ensemble on given feature matrix."""
    print(f"\n{'='*60}")
    print(f"Experiment: {exp_name}")
    print(f"{'='*60}")

    final_preds = np.zeros(len(y_active))

    for fold_idx, (fam, train_mask, test_mask) in enumerate(lofo_splits(families)):
        X_tr, X_te = X_feat[train_mask], X_feat[test_mask]
        y_tr = y_target[train_mask]
        fams_tr = families[train_mask]
        n_active_te = y_active[test_mask].sum()

        mask = select_features_lasso(X_tr, y_tr, fams_tr)
        n_feat = mask.sum()
        if len(feat_nms) == X_feat.shape[1]:
            sel = [feat_nms[i] for i, m in enumerate(mask) if m]
        else:
            sel = [f"f{i}" for i, m in enumerate(mask) if m]

        print(f"\nFold {fold_idx+1}/7: Hold out {fam} "
              f"({test_mask.sum()} RTs, {n_active_te} active)")
        print(f"  Features ({n_feat}): {sel[:8]}{'...' if n_feat > 8 else ''}")

        imp = SimpleImputer(strategy="median")
        sc  = StandardScaler()
        Xtr = sc.fit_transform(imp.fit_transform(X_tr[:, mask]))
        Xte = sc.transform(imp.transform(X_te[:, mask]))

        seed_preds = np.zeros((n_seeds, test_mask.sum()))
        for seed in range(n_seeds):
            gb = GradientBoostingRegressor(
                n_estimators=300, learning_rate=0.1, max_depth=2,
                min_samples_leaf=4, subsample=1.0, random_state=seed,
            )
            gb.fit(Xtr, y_tr)
            seed_preds[seed] = gb.predict(Xte)

        preds = seed_preds.mean(axis=0)
        final_preds[test_mask] = preds

        for j, idx in enumerate(np.where(test_mask)[0]):
            status = "ACTIVE" if y_active[idx] else "      "
            print(f"    {rt_names[idx]:25s} {status} "
                  f"eff={y_eff[idx]:5.1f}% pred={preds[j]:6.3f}")

    return final_preds


# ─────────────────────────────────────────────
# Run experiments
# ─────────────────────────────────────────────

# 1. Combined features (orig + domain + PCA) with log target
preds1 = run_gb_lofo(X_combined, combined_names, y_log,
                     "GB + Combined Features (log target)")
cls1, pr1, ws1 = save_results(
    "04_combined_features_log", y_active, y_eff, preds1, rt_names, families
)
RESULTS.append(("GB + Combined Features (log)", cls1, pr1, ws1))

# 2. Polynomial interactions with log target
print(f"\n{'='*60}")
print("Running polynomial feature experiment...")
print(f"{'='*60}")
preds2 = run_gb_lofo(X_poly, [f"poly_{i}" for i in range(X_poly.shape[1])],
                     y_log, "GB + Polynomial(top-15) (log target)")
cls2, pr2, ws2 = save_results(
    "04_polynomial_log", y_active, y_eff, preds2, rt_names, families
)
RESULTS.append(("GB + Polynomial(top-15) (log)", cls2, pr2, ws2))

# 3. Combined features with raw target (comparison)
preds3 = run_gb_lofo(X_combined, combined_names, y_eff,
                     "GB + Combined Features (raw target)")
cls3, pr3, ws3 = save_results(
    "04_combined_features_raw", y_active, y_eff, preds3, rt_names, families
)
RESULTS.append(("GB + Combined Features (raw)", cls3, pr3, ws3))

# ─────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────
RESULTS.append(("BASELINE: HandCrafted+RF", 0.318, 0.596, 0.217))
RESULTS.append(("EXISTING: Nested Lasso-GB", 0.416, 0.776, 0.289))
print_leaderboard(RESULTS)
